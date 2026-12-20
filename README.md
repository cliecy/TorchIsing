# TorchIsing

Experimental classical simulated annealing for Ising, QUBO and batches of factorization machines. Native CPU, Apple Metal (MPS) and NVIDIA CUDA kernels work directly on factors. No molecular dependencies or external services.

## Quick start

```sh
python -m pip install "git+https://github.com/cliecy/TorchIsing.git@v0.4.0"
```

```python
import torchising as ti

answer = ti.solve([[1, -3], [0, 1]], seed=42)
print(answer.best_solution, answer.best_energy, answer.solver_metadata)
```

For extra dense search use `ti.solve(Q, polish=True)`. Each replica takes up to N additional improving flips. Set an integer limit for a smaller budget. This is optional for QUBO and Ising. Low-rank solvers stay matrix-free and do not support polish.

| Input | One call |
|---|---|
| QUBO or stack of QUBOs | `ti.solve(Q)` |
| Ising spins | `ti.solve_ising(J, h)` |
| FM factors, single or batched | `ti.solve_low_rank(V, w)` |
| Sparse interactions | `ti.solve_sparse((i, j), weights, linear=b)` |
| TorchFM model | `ti.solve_fm(model)` |

[Public and independent comparisons](PUBLIC.md) cover 296 instances with per-case outcomes, including losses. [Download the offline explorer](https://github.com/cliecy/TorchIsing/releases/download/v0.4.0/explorer.html).

[CUDA timings and quality trials](V03.md) include all tested sizes, baseline limitations and raw measurements.

For dense and factor inputs, pass device="cpu", "mps", "cuda" or "cuda:1" to pin execution. Auto prefers CUDA, then MPS for FP32, then CPU. On Macs with the native CPU extension, single host matrices up to 512 × 512, 64 replicas and 2048 steps use CPU by default. This heuristic extrapolates from [M4 Pro measurements](DEVICES.md). GPU-resident inputs on Mac stay on MPS. Results live on the selected device. Use .cpu() when passing results to a CPU model.

| Device | Automatic fast path | Requirements |
|---|---|---|
| CPU | C, FP32 and FP64 | C compiler and Python development headers at installation |
| Apple MPS | Metal, FP32 | MPS-enabled PyTorch with torch.mps.compile_shader |
| NVIDIA CUDA | Triton, FP32 | Compatible Triton, compute capability 8+, dense N or factor rank ≤8192 |

Unsupported fast-path configurations use the PyTorch implementation. Explicit MPS with FP64 is rejected. Pass backend="torch" to force reference execution. Use order="sequential" for cyclic proposals starting at variable zero, especially for several complete dense sweeps. Random proposals remain the default since short sequential runs can miss the tail of a problem.

## Sparse QUBO

```python
import torchising as ti
result = ti.solve_sparse(([0, 1], [1, 2]), [-4, 3], linear=[1, 1, -1])
print(result.best_energy.item())
```

Supply zero-based endpoint vectors, one weight per undirected edge and a linear coefficient per variable. Each pair contributes once. For symmetric Q use Q[i,j]+Q[j,i] and pass the diagonal as linear. Use NumPy arrays, lists or CPU tensors. The default CPU hybrid needs the C extension, returns byte solutions and uses eight replicas and 160 sweeps. Use `mode="single"` for a single-bit baseline. A true `result.solver_metadata["parity_certificate"]` means that all transformed pair preferences could be satisfied exactly under the integer checks.

For bounded-degree graphs use `device="cuda"` or `device="mps"` to enable a separate FP32 independent-set solver with 80 default sweeps. It supports degree up to 128, uses padded neighbors and stores random draws for all sweeps. The colored solver can be slower on small inputs. See [algorithm details](PUBLIC.md).

## Install and run

Python 3.10+ with PyTorch. Install a CUDA build of PyTorch with compatible Triton for the fused backend on Linux.

```sh
git clone https://github.com/cliecy/TorchIsing.git
cd TorchIsing
python -m pip install -e . pytest numpy
python -m pytest -q tests
```

```python
import torch
import torchising as ti

solver = ti.SimulatedAnnealing(num_replicas=64, steps=512, seed=42)
result = solver.solve(torch.tensor([[1., -3.], [0., 1.]]))
print(result.best_solution, result.best_energy, result.runtime)

# Independent objectives, one batch dimension
V = torch.randn(16, 128, 8)
w = torch.randn(16, 128)
result = ti.solve_low_rank(V, w, maximize=True)
print(result.best_energy.shape)
```

For a bRXNGenerator TorchFM instance use `solver.solve_fm(model)`. It maximizes by default and includes lin.bias. To obtain a v0-shaped solution use `result.best_solution.cpu().numpy()[None]`. All other entry points minimize by default. For sequential sweeps set steps to a multiple of N.

## Objectives

* solve, solve_qubo and solve_batch evaluate xᵀQx + offset, including both triangles. A symmetric input splits every pair coefficient equally. A triangular input stores it once. Binary diagonal entries are linear.
* solve_ising evaluates sᵀJs + hᵀs + offset for s = 2x − 1. Diagonal entries contribute constants. Single problem only.
* solve_low_rank evaluates wᵀx + Σᵢ<ⱼ (vᵢ·vⱼ)xᵢxⱼ + offset. Supply [N,K] and [N] or [B,N,K] and [B,N]. This is exact for these factors. No automatic approximation of arbitrary Q.
* Solutions are sorted replica incumbents, duplicates allowed. Runtime is seconds inside the core call including preprocessing and CUDA synchronization, excluding wrapper conversions. Steps count individual proposals per replica. Temperatures decay geometrically from 1 to 0.001. Scale inputs accordingly.

## Why factors?

Cache z = Σ xᵢvᵢ. Subtract self-interaction before flipping i. With d = 1 − 2xᵢ the energy change is d(wᵢ + vᵢ·(z − xᵢvᵢ)). On acceptance add dvᵢ to z. After O(NK) initialization, each proposal takes O(K) arithmetic. Triton assigns one, four or eight warps per replica. All three specialized kernels undo accepted moves after the best step in reverse order. This avoids a full incumbent copy each step. The eager reference still copies O(N) entries per step.

For R replicas and S steps, per-instance storage is O(NK + R(N+K+S)), including host-generated random streams and device history. Long runs can exhaust memory. FP32 drift can change acceptance or incumbent choice even though scores are recomputed at return. Validate sensitive workloads with FP64. No optimality guarantee.

[Measurements](PERFORMANCE.md) · [Research](research/RESEARCH_REPORT.md) · [Roadmap](ROADMAP.md)

MIT. benchmarks/v0.py extracts TorchFM and solver code from bRXNGenerator binary_vae_utils.py at 1fbcf33, with standalone imports. Original notice preserved in LICENSE.
