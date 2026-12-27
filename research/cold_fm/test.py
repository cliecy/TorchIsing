"""Standard library regression tests, with a direct all-pairs oracle."""

import itertools
import math
import os
import random
import struct
import subprocess
import tempfile
from pathlib import Path

root = Path(os.environ.get("WORK", Path(__file__).parent / "out")).resolve()


def invoke(*args, valid=True):
    if args[0] == "solve" and os.environ.get("TEST_REFINE"):
        args = (args[:-1] if args[-1] == "--axis" else args) + ("--refine",)
    elif args[0] == "solve" and os.environ.get("TEST_AXIS") and args[-1] != "--axis":
        args += ("--axis",)
    p = subprocess.run([root / args[0], *args[1:]], check=False, capture_output=True)
    if p.returncode != (0 if valid else 1):
        raise RuntimeError((args, p.returncode, p.stderr))


def pack(b, n, k, nums):
    return struct.pack("<4sIII", b"FMB1", b, n, k) + struct.pack(
        "<" + "d" * b + "f" * (len(nums) - b), *nums
    )


def oracle(x, w, v, bias):
    s = sum(a * y for a, y in zip(w, x))
    for i, t in enumerate(x):
        if t:
            for j in range(i):
                if x[j]:
                    s += sum(a * b for a, b in zip(v[i], v[j]))
    return s + bias


def run_checks():
    rng = random.Random(991920)
    src, dst = Path("input"), Path("output")
    for k in [1, 2, 7, 8, 13, 32, 64]:
        for n in [1, 2, 5, 9, 17, 65]:
            b = 4
            vals = [rng.randint(-8, 8) / 4 for _ in range(b * (1 + n + n * k))]
            src.write_bytes(pack(b, n, k, vals))
            invoke("solve", src, dst, "8")
            invoke("check", src, dst)
            data = dst.read_bytes()
            for r in range(b):
                w = vals[b + n * r : b + n * (r + 1)]
                j = b + n * b + r * n * k
                v = [vals[i : i + k] for i in range(j, j + n * k, k)]
                z = data[16 + 8 * b + r * n : 16 + 8 * b + (r + 1) * n]
                val = struct.unpack_from("<d", data, 16 + 8 * r)[0]
                assert val == oracle(z, w, v, vals[r])
                if n <= 9:
                    assert val == min(
                        oracle(y, w, v, vals[r])
                        for y in itertools.product([0, 1], repeat=n)
                    )
            dst.unlink()
            invoke("solve", src, dst, "8")
            assert data == dst.read_bytes()
            dst.unlink()
    for vals in [[0, 0, 0], [1, 2, 1024], [1e12, -262144, -1024]]:
        src.write_bytes(pack(1, 1, 1, vals))
        invoke("solve", src, dst)
        invoke("check", src, dst)
        for bad in [
            b"",
            dst.read_bytes()[:-1],
            dst.read_bytes()[:-1] + b"\x02",
            dst.read_bytes()[:16] + struct.pack("<d", math.nan) + b"\x01",
        ]:
            dst.write_bytes(bad)
            invoke("check", src, dst, valid=False)
        dst.unlink()
    good = pack(1, 1, 1, [0, 0, 1])
    for raw in [
        b"",
        good[:-1],
        good + b"1",
        b"X" + good[1:],
        pack(0, 1, 1, []),
        pack(1, 1, 65, [0] * 67),
        pack(1, 0, 1, [0]),
        pack(1, 1, 1, [0, 0, 1025]),
        pack(1, 1, 1, [0, 262145, 0]),
        pack(1, 1, 1, [math.inf, 0, 0]),
        pack(1, 1, 1, [0, math.nan, 0]),
        pack(1, 1, 1, [0, 0, math.inf]),
    ]:
        src.write_bytes(raw)
        invoke("solve", src, dst, valid=False)
        assert not dst.exists()
    src.write_bytes(good)
    invoke("solve", src, src, valid=False)
    assert src.read_bytes() == good
    # Zero witness must not conceal malformed coefficients.
    for vals, valid in [
        ([0, 0, 1024, 2**-20], False),
        ([0, 0, -1024, 2**-149], False),
        ([0, 0, 512, -512, 512, 512], True),
        ([0, 0, 512, 512, 512, 512, 2**-149], False),
        ([0, 0] + [128]*64, True),
        ([0, 0] + [1024]*64, False),
        ([0, math.nan, 0], False),
        ([0, math.inf, 0], False),
        ([0, 0, math.nan], False),
        ([0, -262145, 0], False),
        ([1e12+1, 0, 0], False),
    ]:
        k = len(vals)-2
        src.write_bytes(pack(1, 1, k, vals))
        invoke("solve", src, dst, valid=valid)
        assert dst.exists() == valid
        dst.write_bytes(struct.pack("<4sIIIdB", b"FMR1", 1, 1, k, vals[0], 0))
        invoke("check", src, dst, valid=valid)
        dst.unlink()
    src.write_bytes(good)
    invoke("solve", src, dst)
    result = dst.read_bytes()
    for bad in (result+b"x", b"X"+result[1:], result[:8]+b"\xff"*4+result[12:]):
        dst.write_bytes(bad)
        invoke("check", src, dst, valid=False)
    dst.write_bytes(result)
    for bad in (good[:i] for i in range(len(good))):
        src.write_bytes(bad)
        invoke("solve", src, "never", valid=False)
        invoke("check", src, dst, valid=False)
    for dims in [(32, 1048576, 64), (2**32-1,)*3, (33, 1, 1), (1, 1048577, 1)]:
        src.write_bytes(struct.pack("<4sIII", b"FMB1", *dims))
        invoke("solve", src, "never", valid=False)
        invoke("check", src, dst, valid=False)
    dst.unlink()
    src.write_bytes(good)
    import resource
    import signal

    def short_write():
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        resource.setrlimit(resource.RLIMIT_FSIZE, (10, 10))

    child = subprocess.run([root/"solve", src, dst], preexec_fn=short_write,
                           capture_output=True)
    assert child.returncode == 1 and not dst.exists()
    # Strongly cancelling pairs, zero factors, inactive or singleton band.
    for n, k in [(17, 1), (19, 3), (127, 8), (65, 16), (40, 64)]:
        for nonzero in (0, 1, 2, n):
            v = [[rng.randint(-8, 8)/4 if i < nonzero else 0 for _ in range(k)]
                 for i in range(n)]
            w = [rng.randint(-8, 8)/4 for _ in range(n)]
            for shift in (-1e12, 0, 1e12):
                src.write_bytes(pack(1, n, k, [shift]+w+sum(v, [])))
                invoke("solve", src, dst, "32", "4294967295")
                invoke("check", src, dst)
                raw = dst.read_bytes()
                assert oracle(raw[24:], w, v, shift) == struct.unpack_from("<d",raw,16)[0]
                if shift == -1e12:
                    original = raw[24:]
                assert raw[24:] == original
                dst.unlink()
    # The same checker must reject a malformed later, unselected row.
    for k in (1, 8, 32, 64):
        src.write_bytes(pack(2, 1, k, [1, 2, 0, 0] + [0]*(2*k-1) + [math.nan]))
        dst.write_bytes(struct.pack("<4sIIIddBB", b"FMR1", 2, 1, k, 1, 2, 0, 0))
        invoke("check", src, dst, valid=False)
        dst.unlink()
        invoke("solve", src, dst, valid=False)
    for n in [8192, 8193]:
        src.write_bytes(pack(1,n,1,[0]+[-1]*n+[0]*n))
        invoke("solve", src, dst, "auto")
        invoke("check", src, dst)
        assert dst.read_bytes()[24:] == bytes([1])*n
        dst.unlink()
    # Equal rows reduce to a cardinality objective. Verify both
    # orientations of a dominant axis against all possible counts.
    for k in (4, 8, 32, 64):
        n = 8193
        offset = -127.25
        w = -2345.25
        for sign in (-1, 1):
            src.write_bytes(pack(1, n, k, [offset]+[w]*n+([0]*(k-1)+[sign])*n))
            invoke("solve", src, dst, "16", "--axis")
            invoke("check", src, dst)
            data = dst.read_bytes()
            best = min(offset+w*j+j*(j-1)/2 for j in range(n+1))
            assert struct.unpack_from("<d",data,16)[0] == best
            dst.unlink()
    # Exercise the split search with exact cancellation. Disjoint
    # opposite vector pairs have a unique optimum when both are selected.
    for k in (8, 12, 13, 16, 32):
        n = 2*k+1
        v = []
        for a in range(k):
            for sign in (1, -1):
                v.extend(sign*1024 if a == j else 0 for j in range(k))
        v.extend([0]*k)
        src.write_bytes(pack(1, n, k, [10**12] + [1]*(n-1) + [7] + v))
        invoke("solve", src, dst, "64", "4294967295")
        invoke("check", src, dst)
        data = dst.read_bytes()
        assert data[24:] == bytes([1]*(n-1)+[0])
        assert struct.unpack_from("<d", data, 16)[0] == 10**12+k*(2-1024**2)
        dst.write_bytes(data[:24]+data[24:][::-1])
        invoke("check", src, dst, valid=False)
        dst.unlink()
    # Exercise the shortened update range and the histogram on a flat tie.
    n = 193
    for k in (8, 16):
        src.write_bytes(pack(1, n, k, [-4] + [0.5]*n + ([1]+[0]*(k-1))*n))
        invoke("solve", src, dst, "24", "0")
        invoke("check", src, dst)
        assert dst.read_bytes()[24:] == bytes(n)
        dst.unlink()
    # A coherent field cancels half the projection. Alternating scales
    # populate the exterior list. Check against integer prefix products.
    for k in (16, 32, 64):
        n = 8448
        coeff = [1 if i%4 else 2 for i in range(n)]
        total = sum(coeff)
        rows = [q if j == k-1 else 0 for q in coeff for j in range(k)]
        w = [(q*q-total*q)/2 for q in coeff]
        src.write_bytes(pack(1,n,k,[-0.25]+w+rows))
        invoke("solve", src, dst, "65")
        invoke("check", src, dst)
        data = dst.read_bytes()
        count = sum(u*b for u,b in zip(coeff,data[24:]))
        assert struct.unpack_from("<d",data,16)[0] == count*(count-total)/2-0.25
        dst.unlink()
    for b,n,k in ((2**32-1,1,1), (32, 2**32-1, 64), (32, 1048576, 64)):
        src.write_bytes(struct.pack("<4sIII", b"FMB1", b,n,k))
        invoke("solve", src, dst, valid=False)
        assert not dst.exists()
    src.write_bytes(good)
    invoke("solve", src, dst, "1", "4294967296", valid=False)
    for flags in [("--axis", "--refine"), ("--refine", "--axis"), ("--unknown",)]:
        p = subprocess.run([root / "solve", src, dst, *flags], capture_output=True)
        assert p.returncode == 1 and not dst.exists()
    for arg in ["", "-1", "abc", "1z", "4097", "4294967296"]:
        invoke("solve", src, dst, arg, valid=False)
    for seed in ["", "-1", "4294967296"]:
        invoke("solve", src, dst, "1", seed, valid=False)
    invoke("solve", "", dst, valid=False)
    invoke("solve", src, "", valid=False)
    invoke("check", src, "", valid=False)
    print(
        "248 valid rows passed, 112 enumerated, 8 cardinality oracles, malformed and boundary checks passed"
    )


def test():
    with tempfile.TemporaryDirectory() as tmp:
        cwd = Path.cwd()
        try:
            os.chdir(tmp)
            run_checks()
        finally:
            os.chdir(cwd)


if __name__ == "__main__":
    test()
