# Optional CPU cross-check

This separate tool evaluates only the quadratic term. It does not participate
in solver selection, scoring or package installation. From this directory,
use Python with NumPy and pytest. On Linux, try a serial build in a fresh
scratch directory. Without a compiler the same test exercises NumPy.

```sh
scratch=$(mktemp -d) || exit 1
cp audit.c simd.py test_audit.py "$scratch/"
cd "$scratch" || exit 1
python -m pytest -q test_audit.py
if cc -O3 -fopenmp-simd -fPIC -shared audit.c -o candidate.so; then
    mv candidate.so audit.so
fi
python -c 'import simd; print("native" if simd._native else "NumPy")'
python -m pytest -q test_audit.py
```

Only load a library you built yourself. Do not add global architecture
flags. The native kernel requires AVX512F and FMA, aligned C-contiguous
FP32 A and FP64 x. Missing libraries, unsupported hardware and other
supported real layouts use NumPy. Call `simd.simd(A, x)` and add any field
and offset separately. Use finite inputs representable in FP64. Do not
downcast A for this check. Different reduction orders can disagree near
cancellation. This is an ordinary FP64 diagnostic, never a certificate.
