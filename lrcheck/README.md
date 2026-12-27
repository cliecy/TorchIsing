# Fixed-factor score replay

After installing the branch, run `python -I lrcheck/sample.py` from the
checkout. This CPU example reuses one Ridge instance over six changing
linear vectors. It checks every returned row on the original synthetic
dyadic grid before printing its batch mean. The integer accumulator and
exact equality check are specific to these scales and dimensions. Do not
use this checker for arbitrary real inputs. This is a score check, not
a memory measurement, optimality proof or comparison of runtimes.

## CPU active search on Linux

Run `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -I lrcheck/memory.py`
after wheel installation. Separate processes compare default batching with
`memory_rows=2` on the same 8 × 512 × 24 synthetic factors. Each times the
first solve and ten more calls reusing inputs with matching seeds 0–10.
Import, generation and independent integer checks are outside solve times.
Each Boolean compares all returned bits for that call. Batch arithmetic may
change close decisions. Check scores even when bits differ.

Growth is the increase in Linux VmHWM (KiB) from after input creation through
all calls and checks. It includes allocator effects and may be zero after
an earlier peak. This one observation cannot bound memory on other shapes
or devices. The solver keeps all inputs resident and chunks selected temporaries.
