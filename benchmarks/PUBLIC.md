# Reproducing the public suite

Use a clean v0.4.0 checkout with a C compiler and Python headers. The CPU sparse extension must be built. Python 3.14.11 on the M4 Pro and 3.12.15 on Linux were used. Run from the repository root. The data belong to their original publishers and are downloaded separately.

```sh
python -m pip install -e . pytest torch==2.16.0 numpy==2.5.5 openjij==0.13.0 jij-cimod==1.7.5 dimod==0.12.24 dwave-samplers==1.9.0
python -m pytest -q tests
python -m benchmarks.public_data
python -m benchmarks.public_report
python -m benchmarks.validation
python -m benchmarks.explorer
```

The last three commands audit the archived trial records, regenerate the CSV summaries and build experiments/validation/explorer.html. Keep assertions enabled. File digests are based on uncompressed bytes. Missing public downloads, a changed upstream file, any missing trial, score mismatch or a recorded failure should be investigated before interpreting results.

## Fresh trials

Use the first command on the Mac, the second on Linux. These scripts append to public-*.jsonl at the repository root, skip completed keys on reruns and record exceptions. Start in a fresh directory for each change of code, hardware or configuration. Do not reuse logs from a partial line after a crash. Collect all six output files in one working directory for the final audit.

```sh
OMP_NUM_THREADS=1 python -m benchmarks.public fresh ocean jij hybrid
OMP_NUM_THREADS=1 python -m benchmarks.public unseen ocean jij hybrid
```

In a **separate checkout** run `python -m benchmarks.validation --archive` to replace that checkout's validation archive with your new trials. Run `python -m benchmarks.explorer` to inspect the new results. The normal audit without the flag uses checked-in data.

## Earlier experiments

The historical protocol below ran on the M4 Pro in the listed groups, including development runs before the advanced modes were added. The pairing and hybrid follow-ups are exploratory. Use a separate results directory for each new experiment and retain failures.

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

The Linux GPU tests used an idle RTX 4090, driver 595.112.07, Triton 3.9.0 and CUDA 13.2. Check GPU usage before reproducing.

```sh
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.public_gpu
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.large_graph cuda
```

For development logs, `python -m benchmarks.public_report --archive` packs local public-*.jsonl files into experiments/public, excluding fresh and unseen trials. Use a separate checkout for this operation. The comparison table uses 'ti' for cyclic plus pair moves, 'base' for single flips, 'shuffle' for 20 shuffled sweeps, 'long' for 48, 'plus' for 80, 'extended' for 160 and 'hybrid' for 160 with parity checks and small-instance tabu refinement. A positive delta favors TorchIsing. Ratios above one favor TorchIsing.
