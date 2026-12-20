# 0.1.0
Initial experimental release with classical dense and FM annealing, Triton replay, v0 and pilot data.

# 0.2.0
Automatic device and backend selection, native FP32/FP64 CPU, Metal, dense Triton, sequential proposals, one-call solve and Ocean comparison. Default device changed from CPU to auto.

# 0.2.1
Install NumPy for array interoperability and warning-free clean PyTorch startup.

# 0.3.0
Fused CUDA through width 8192, asynchronous transfers, one-call model helpers and optional dense steepest descent. See V03.md.

# 0.4.0
Added solve_sparse with native CPU annealing, pair moves, a signed parity check and tabu refinement. CUDA and MPS have a bounded-degree colored solver. Public comparison and generalization panels cover 296 cases.

# Unreleased
Cooperative threadgroup-per-replica Metal kernel in torchising/coop.h for dense and low-rank runs up to width 4096, preserving accepted moves and energies. See DEVICES.md.
