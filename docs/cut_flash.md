# FlashCut

Build with `python setup.py build_ext --inplace -j 1` in the project environment.
The optional native opening is independent of the existing extensions.

```python
from torchising.cut_flash import FlashCut

p = FlashCut(([0, 1, 2], [1, 2, 0]), [2, -3, 1], n=3)
r = p.step(17)
print(r.best_solution, r.best_energy)
```

Use CPU edge vectors with zero-based indices. Repetitions add, self-loops
contribute zero and an optional Boolean mask selects rows. The objective is
the sum of signed weights across the returned binary partition. Use a new
instance per search. The first call needs no CUDA initialization for CPU
inputs. Repeat `step(seed)` with fresh seeds for best-so-far snapshots.
The caller can stop between calls. There is no deadline guarantee.

SprintCut handles path conditioning unchanged, including CPU-only enumeration
with `device="cpu"` on supported path graphs. Only completed enumeration
certifies optimality. Other graphs use the default CUDA mode. The CPU opens
with a shuffled greedy pass and incremental-field annealing for integral
weights with absolute sum below 2^29 and up to one million rows. Otherwise
(or without _flash) it uses SprintCut's conditional-expectation opening.
Later general calls use QuickCut kernels, requiring CuPy, CUDA capability
6 or higher, at most 32768 vertices and at most 64 first-fit colors.
The CPU incumbent is retained even if a GPU batch scores worse.
GPU proposals use FP32 and are checked against original FP64 rows.
Construction time is reported separately. Include it and synchronize
before comparing end-to-end times. Cold driver and JIT startup can dominate.

For an installed build use `python -m pip install .` from a clean checkout
with C++ and Python headers. Check `python -I -c "import torchising._flash"`
or run `python -I review/gate/gate.py --require-native` for all eight modules. The conditional opening
needs `_opening`. If unavailable on that route, the first step raises
RuntimeError. Wide weights can bypass annealing. A cold first batch or
a short deadline can favor the simpler opening. No universal speedup.
