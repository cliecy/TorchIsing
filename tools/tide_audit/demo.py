"""Compare the same directed coefficients without changing solver scoring."""
from pathlib import Path

import numpy as np

from .score import SpinAudit


def main():
    a = np.zeros((9, 9), dtype=np.float32)
    a[0, [0, 1, 8]] = [2.**90, 1, -2.**90]
    h = np.arange(9, dtype=np.float32) / 16
    s = np.ones(9)
    offset = -0.25
    reference = s @ a.astype(float) @ s + h.astype(float) @ s + offset
    print("NumPy FP64", reference)
    lib = Path(__file__).with_name("tide.so")
    if not lib.is_file() or lib.is_symlink():
        print("NumPy only (no local tide.so)")
        return
    try:
        audit = SpinAudit(lib)
    except RuntimeError as exc:
        print("NumPy only", exc)
        return
    value = audit(a, s, h, offset)
    exact = audit(a, s, h, offset, exact=True)
    print("Tide AVX2/FMA with cancellation fallback", value)
    print("Rounded exact sum", exact, "absolute errors", abs(reference-exact), abs(value-exact))
    assert value == exact == 3.0


if __name__ == "__main__":
    main()
