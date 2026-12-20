# TorchIsing

Experimental classical simulated annealing for Ising, QUBO and batches of factorization machines. The CUDA path works directly on factors. No molecular dependencies or external services.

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
if torch.cuda.is_available():
    solver = ti.SimulatedAnnealing(device="cuda", backend="triton", steps=512)
result = solver.solve_low_rank(V, w, maximize=True)
print(result.best_energy.shape)
```

For a bRXNGenerator TorchFM instance use `solver.solve_fm(model)`. It maximizes by default and includes lin.bias. To obtain a v0-shaped solution use `result.best_solution.cpu().numpy()[None]`. All other entry points minimize by default. Triton supports only FP32 FM/low-rank inputs of rank 1–1024. Use backend="torch" for dense inputs or FP64.

## Objectives

* solve, solve_qubo and solve_batch evaluate xᵀQx + offset, including both triangles. A symmetric input splits every pair coefficient equally. A triangular input stores it once. Binary diagonal entries are linear.
* solve_ising evaluates sᵀJs + hᵀs + offset for s = 2x − 1. Diagonal entries contribute constants. Single problem only.
* solve_low_rank evaluates wᵀx + Σᵢ<ⱼ (vᵢ·vⱼ)xᵢxⱼ + offset. Supply [N,K] and [N] or [B,N,K] and [B,N]. This is exact for these factors. No automatic approximation of arbitrary Q.
* Solutions are sorted replica incumbents, duplicates allowed. Runtime is seconds inside the core call including preprocessing and CUDA synchronization, excluding wrapper conversions. Steps count individual proposals per replica. Temperatures decay geometrically from 1 to 0.001. Scale inputs accordingly.

## Why factors?

Cache z = Σ xᵢvᵢ. Subtract self-interaction before flipping i. With d = 1 − 2xᵢ the energy change is d(wᵢ + vᵢ·(z − xᵢvᵢ)). On acceptance add dvᵢ to z. After O(NK) initialization, each proposal takes O(K) arithmetic. Triton assigns a warp per replica and undoes accepted moves after the best step in reverse order. This avoids a full incumbent copy each step. The eager reference still copies O(N) entries per step.

For R replicas and S steps, per-instance storage is O(NK + R(N+K+S)), including host-generated random streams and device history. Long runs can exhaust memory. FP32 drift can change acceptance or incumbent choice even though scores are recomputed at return. Validate sensitive workloads with FP64. No optimality guarantee.

[Measurements](PERFORMANCE.md) · [Research](research/RESEARCH_REPORT.md) · [Roadmap](ROADMAP.md)

MIT. benchmarks/v0.py extracts TorchFM and solver code from bRXNGenerator binary_vae_utils.py at 1fbcf33, with standalone imports. Original notice preserved in LICENSE.
