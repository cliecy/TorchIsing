# TorchIsing

Experimental classical simulated annealing for Ising, QUBO, sparse graphs, and batches of factorization machines. Native CPU (C), Apple Metal (MPS), and NVIDIA CUDA (Triton) kernels operate directly on dense matrices or low-rank factors with no external solver services.

**Frontier branch** · These examples use `cliecy/torchising-frontier`.
The package metadata still says `0.4.0`. Installing the older tag or an
index package with that version does not select this code. The existing
solver defaults are unchanged. This is a source branch, not a GitHub
Release. Use the named branch once available. A plain clone selects the
default branch. For the older stable code see [v0.4.0](#install-the-tagged-release).

[中文快速开始](START-zh.md) · [Solver selection](docs/integration.md) · [Paired checks](docs/paired.md) · [Synthetic results](docs/paired_results.md) · [Source tools](docs/source-tools.md)

**Choose a starting point**

- Have Q, Ising couplings, factors or COO edges? Start with the [installed APIs](#quick-start).
  The CPU check below needs no benchmark packages or GPU.
- Reusing a model, seeking a proof or optimizing a callback? See the
  [explicit routes](docs/integration.md). Installing the branch alone does
  not select these algorithms.
- Want runnable scripts? [Clone the branch](#run-this-checkout) and open
  [examples](examples/README.md). Standalone tools have separate builds.
  For signed integer binary objectives with linear costs, see the experimental
  [COO search](research/field_coo/README.md) (manual Linux C++17 build, dense storage).

## Install the branch

Use a new environment, even if you already have TorchIsing. On Linux with
Python 3.12 and Git, start with CPU PyTorch. For CUDA or macOS, install a
matching PyTorch build instead of the CPU index command.

```sh
python3.12 -m venv .venv-frontier
. .venv-frontier/bin/activate
python -m pip install "torch>=2.3" --index-url https://download.pytorch.org/whl/cpu
python -m pip install "git+https://github.com/cliecy/TorchIsing.git@cliecy/torchising-frontier"
python -I - <<'PY'
import torch
import torchising
from torchising.recommend import solve
from torchising.low_rank_ridge import Ridge  # Branch API check

q = torch.tensor([[-1., 1.], [0., -2.]], dtype=torch.double)
answer = solve(Q=q, device="cpu", seed=7)
x = answer.best_solution.double()
assert (x @ q @ x).item() == answer.best_energy.item() == -2
print(torchising.__file__, x.tolist(), answer.best_energy.item())

# Two binary variables with pair coefficient 2. Check the original terms.
v = torch.tensor([[1.], [2.]], dtype=torch.double)
w = torch.tensor([-1., -2.], dtype=torch.double)
fm = torchising.solve_low_rank(v, w, device="cpu", seed=7)
coo = torchising.solve_sparse(([0], [1]), [2], linear=w, mode="colored",
                              device="cpu", seed=7)
for result in (fm, coo):
    a, b = result.best_solution.tolist()
    assert result.best_energy.item() == -a - 2*b + 2*a*b
    print(result.best_energy.item())
PY
```

The QUBO has tied minima. Check the score rather than a specific bit string.
`-I` ignores the current directory and `PYTHONPATH`. Check that the printed
module is in the new environment's site-packages. Avoid editable installs
for these checks. The additional router is explicit through
`torchising.recommend.solve`.

The last two checks minimize the same objective via different inputs.
They verify each answer independently. The explicit FP32 colored path
works without native code for degree ≤128. The default CPU sparse solver
needs the native extension. The Ridge import checks for branch code.
For a Git install record the resolved commit with `python -m pip freeze`.
Use that commit in place of the branch name to pin subsequent installs.

## Run this checkout

For scripts and tests, use a source checkout. In a fresh environment with
PyTorch, use these commands **instead of** the Git installation above.
If you already have the branch checked out, start at the install command.

```sh
git clone --single-branch --branch cliecy/torchising-frontier https://github.com/cliecy/TorchIsing.git
cd TorchIsing
git rev-parse HEAD
python -m pip install .
python -I examples/frontier_start.py
python -I examples/frontier_tasks.py
python -I review/gate/gate.py
```

Save the printed commit alongside any results. The wheel installs the
`torchising` package. The sdist adds build sources, tests, selected helpers
and the wheel test runner. Keep the matching checkout for the full examples,
installation gate, research tools and comparison scripts.

The examples check original objectives and cover low-rank search, black-box
queries, bounds and sparse graphs. Python 3.10+, PyTorch ≥2.3 and NumPy ≥1.24
are required. Install C/C++ compilers and Python headers before building for
native CPU search. Add `--require-native` to the [gate](review/gate/README.md) to check the eight
extensions. Without them, eager CPU search remains available but some sparse
operations are unavailable. Use `python -m pip install ".[test]"` for pytest
and SciPy. Fused NVIDIA paths need a compatible driver, CUDA PyTorch, Triton
and SM80+. For optional CUDA 12 graph routines use
`python -m pip install ".[sparse-gpu]"` (CuPy and SciPy).

For fixed factors and changing costs see [Flux and Edge](docs/flux_edge.md), [Pulse](docs/flux_pulse.md) or [Ridge](docs/flux_ridge.md).
For a deterministic binary reward, try [anchor search](examples/binary_anchor.py). Run `python -I examples/binary_anchor.py` from the checkout after installation.
For ordered bits with short runs see [periodic search](docs/algorithms.md#ordered-binary-rewards).
For independently measured square layouts see [compact transfer](examples/compact_layout.md)
or [optional geometry reuse](docs/integration.md#repeated-layouts-and-independent-checks).
From the checkout, try [low-rank replay](lrcheck/README.md),
[experimental GP suggestions](gpq/README.md) or
[save and verify CPU answers](docs/paired.md#save-and-verify-the-actual-synthetic-solution--保存当次返回位串).
For an offline check of a separate external solver see [sbcheck](sbcheck/README.md).

To test the installed branch without importing a local source tree, run
this focused check from the root after installing the test extra. The
regular development suite can use an editable install in a separate venv.

```sh
python -I -m pytest --import-mode=importlib -q -rs tests/test_recommend.py tests/test_layout_compact.py
```

### Check the full test suite against a wheel

From a trusted checkout, build with `python -m pip install build` and
`python -m build` (wheel from sdist). In a fresh venv with the matching
PyTorch installed, run the following from the checkout or unpacked sdist
with a single matching wheel in `dist/`. The test extra requires pytest and SciPy.

```sh
python -m pip install pytest scipy dist/*.whl
python -I review/gate/wheel_tests.py --collect-only tests
python -I review/gate/wheel_tests.py
```

The runner checks the imported package against the venv's installed file
list and stages the tests, selected helpers and public scorecard in a
temporary directory without package sources. It accepts pytest arguments
relative to that directory. Optional backends and comparator libraries may
skip tests. Check native availability separately with
`python -I review/gate/gate.py --require-native` from the checkout.

A bare isolated pytest run with importlib mode omits the checkout and
`tests/` from the import path. Some tests import `benchmarks` or
`test_devices` from those directories. They ship as test support in the
sdist and are unnecessary for normal wheel use.

## Install the tagged release

The tag below predates the additional interfaces in this checkout.

Requires Python 3.10+ and PyTorch (with a CUDA build and compatible Triton for the fused CUDA backend, and a C compiler + Python development headers for the native CPU and sparse extensions).

```sh
python -m pip install "git+https://github.com/cliecy/TorchIsing.git@v0.4.0"
```

For local development and tests of that tag in a separate environment:

```sh
git clone --branch v0.4.0 https://github.com/cliecy/TorchIsing.git
cd TorchIsing
python -m pip install -e ".[test]"
python -m pytest -q
```

## Quick start

The sparse CPU example requires the native extension.

```python
import torch
import torchising as ti

# Single QUBO (minimization by default)
answer = ti.solve([[1, -3], [0, 1]], seed=42)
print(answer.best_solution, answer.best_energy, answer.solver_metadata)

# Optional steepest-descent polish for dense QUBO / Ising
refined = ti.solve([[1, -3], [0, 1]], seed=42, polish=True)

# Batched low-rank factorization machines (matrix-free)
V = torch.randn(16, 128, 8)
w = torch.randn(16, 128)
result = ti.solve_low_rank(V, w, maximize=True)
print(result.best_energy.shape)

# Sparse undirected interactions
sparse = ti.solve_sparse(([0, 1], [1, 2]), [-4, 3], linear=[1, 1, -1])
print(sparse.best_energy.item())
```

### Reading a result

```python
meta = sparse.solver_metadata
print(meta["backend"], meta["parity_certificate"])  # sparse False
print(answer.solver_metadata["backend"], answer.solver_metadata["fallback_reason"])
```

- `best_energy` is the best score among the returned candidates. It is not a bound, and the API reports no optimality gap.
- `parity_certificate=True` (sparse `hybrid` only) proves the answer optimal. `False` means unproven, not suboptimal.
- `backend` names the kernel that actually ran. `device="auto"` and `backend="auto"` choose separately, so eager PyTorch (`"torch"`) can run on a GPU. `fallback_reason` says why `auto` chose eager PyTorch and is `None` otherwise. A missing extension, Triton or Metal compiler also raises a `RuntimeWarning` when the fallback happens. Requesting an unavailable backend by name raises `ValueError`.
- Without the C extension, dense CPU calls fall back to PyTorch. Sparse CPU modes other than `colored` raise `RuntimeError`.
- FP32 backends and `colored` also score in FP32. For precision-sensitive work, rescore `solutions` with your original FP64 coefficients.

For reusable solver configuration or `bRXNGenerator` `TorchFM` models (`solve_fm` maximizes by default and includes `lin.bias`; use `result.best_solution.cpu().numpy()[None]` for v0 shape):

```python
solver = ti.SimulatedAnnealing(num_replicas=64, steps=512, seed=42)
result = solver.solve(torch.tensor([[1.0, -3.0], [0.0, 1.0]]))
```

## API overview

| Input | Entry point | Notes |
|---|---|---|
| QUBO or batch of QUBOs | `ti.solve(Q)` / `ti.solve_batch(Q)` | Evaluates $x^\top Q x + \text{offset}$; supports `polish=True` (or integer limit) |
| Ising spins ($s \in \{-1, +1\}^N$) | `ti.solve_ising(J, h)` | Evaluates $s^\top J s + h^\top s + \text{offset}$; single problem, supports `polish` |
| Low-rank FM factors | `ti.solve_low_rank(V, w)` | Matrix-free $O(K)$ updates for `[N, K]` or `[B, N, K]`; no `polish` |
| Sparse undirected graph | `ti.solve_sparse((i, j), v, linear=b)` | Unique undirected edges in every mode ([merge repeats first](docs/algorithms.md#repeated-edges)), zero-based indices; CPU hybrid (default) or GPU colored |
| `TorchFM` model | `ti.solve_fm(model)` | Maximizes by default and includes `lin.bias` |

## Devices and backends

Pass `device="cpu"`, `"mps"`, `"cuda"`, or `"cuda:1"` to pin execution (`device="auto"` prefers CUDA, then MPS for FP32, then CPU). Results stay on the selected device; call `.cpu()` when passing them to a CPU model.

| Device | Automatic fast path | Requirements |
|---|---|---|
| CPU | C (`native`, FP32 & FP64; `sparse` CSR, FP64) | C compiler and Python development headers at install |
| Apple MPS | Metal (`metal`, FP32; cooperative threadgroup for $K \le 4096$) | MPS-enabled PyTorch with `torch.mps.compile_shader` |
| NVIDIA CUDA | Triton (`triton`, FP32) | Compatible Triton, compute capability 8+, dense $N$ or rank $K \le 8192$ |

- On Macs with the native CPU extension, single host-resident matrices up to $512 \times 512$, 64 replicas, and 2,048 steps default to CPU to avoid Metal dispatch overhead; GPU-resident inputs stay on MPS.
- Unsupported shapes/dtypes fall back to eager PyTorch (`backend="torch"` forces reference execution). Explicit MPS with FP64 raises `ValueError`.
- Use `order="sequential"` for cyclic variable proposals (recommended for several complete dense sweeps, with `steps` a multiple of $N$); `order="random"` remains default.
- For sparse QUBO, the default CPU `mode="hybrid"` uses 8 replicas and 160 sweeps with CSR fields, shuffled sweeps, adjacent pair moves, small-instance tabu intensification, and an exact parity optimality check (`solver_metadata["parity_certificate"]`). Use `mode="single"` for a single-bit baseline, or `device="cuda"` / `"mps"` for the bounded-degree ($\le 128$) FP32 `colored` solver (80 default sweeps).

## Documentation

The benchmark tables, archives and release explorer below describe earlier
experiments under their own protocols. They do not measure this branch.
For a fresh local comparison use [paired checks](docs/paired.md).

| Document | Contents |
|---|---|
| [`docs/algorithms.md`](docs/algorithms.md) | Objectives, low-rank factor caching, reverse replay, dense polish, sparse hybrid & GPU colored solvers, precision and memory tradeoffs |
| [`docs/benchmarks.md`](docs/benchmarks.md) | Equal-time Ocean/OpenJij comparison on 456 cases, FP32 audit, the earlier fixed-work comparison (including all 35 losses), CUDA 8192 scaling, dense polish trials, CPU/Metal/CUDA latency, and pilot runs ([offline explorer](https://github.com/cliecy/TorchIsing/releases/download/v0.4.0/explorer.html)) |
| [`docs/reproducing.md`](docs/reproducing.md) | End-to-end reproduction and archive audit commands for every benchmark suite |
| [`docs/research.md`](docs/research.md) | Literature notes, prior work on the core ideas, competitor screening matrix, chronological research log, open questions, and roadmap ([BibTeX](docs/references.bib)) |
| [`CHANGELOG.md`](CHANGELOG.md) | Version history |

## Project structure

```text
TorchIsing/
├── torchising/          # Core Python API, Triton/Metal/C kernels, polish & sparse solvers
├── tests/               # Pytest unit and cross-device parity suite
├── docs/                # Consolidated documentation (algorithms, benchmarks, reproducing, research)
├── benchmarks/          # Benchmark harnesses, dataset loaders, and audit/report scripts
├── experiments/         # Archived trial logs, CSV scorecards, and offline HTML explorer
│   ├── v0.1-pilot/      # Low-rank FM pilot runs
│   ├── v0.2-devices/    # Cross-device latency and dense Ocean holdout runs
│   ├── v0.3-cuda/       # Wide CUDA scaling (up to N=8192) and dense polish runs
│   ├── public/          # v0.4 development/test public graph suite archives
│   ├── public-pilot/    # Excluded preliminary public-loader pilot archive
│   ├── validation/      # v0.4 296-case fresh & unseen scorecard and explorer
│   ├── equal-time/      # Protocol, tuning, historical and frozen equal-time runs
│   └── precision/       # FP32 traces, FP32/FP64 pairs, scaling and device checks
├── CHANGELOG.md
├── LICENSE
├── pyproject.toml
└── setup.py
```

## License

MIT ([`LICENSE`](LICENSE)). `benchmarks/v0.py` extracts `TorchFM` and baseline solver code from `bRXNGenerator` `binary_vae_utils.py` at `1fbcf33` with standalone imports; the original notice is preserved in `LICENSE`.
