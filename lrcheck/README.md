# Fixed-factor score replay

After installing the branch, run `python -I lrcheck/sample.py` from the
checkout. This CPU example reuses one Ridge instance over six changing
linear vectors. It checks every returned row on the original synthetic
dyadic grid before printing its batch mean. The integer accumulator and
exact equality check are specific to these scales and dimensions. Do not
use this checker for arbitrary real inputs. This is a score check, not
a memory measurement, optimality proof or comparison of runtimes.
