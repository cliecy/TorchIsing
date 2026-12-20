"""Canonical maximization: linear @ x + sum(v * x[i] * x[j])."""

from pathlib import Path
import numpy as np
import gzip, hashlib, urllib.request

ROOT = Path(".data")
GRAPHS = [*range(1, 68), 70, 72, 77, 81]
LIB = ["50", "100", "250", "500", "1000", "2500", "gka"]


def files():
    for num in GRAPHS:
        yield f"G{num}", f"https://web.stanford.edu/~yyye/yyye/Gset/G{num}"
    for size in LIB:
        name = f"bqp{size}"
        suffix = "gz" if size in ("1000", "2500", "gka") else "txt"
        yield (
            name + ".txt",
            f"https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/{name}.{suffix}",
        )


def download():
    ROOT.mkdir(exist_ok=True)
    for name, url in files():
        dest = ROOT / name
        if not dest.exists():
            data = urllib.request.urlopen(url, timeout=180).read()
            if url.endswith(".gz"):
                data = gzip.decompress(data)
            dest.write_bytes(data)


def instances():
    for filename, url in files():
        path = ROOT / filename
        graph = filename.startswith("G")
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        a = np.fromstring(raw, dtype=np.int64, sep=" ")
        start = 0 if graph else 1
        for idx in range(1, 2 if graph else int(a[0]) + 1):
            n, m = map(int, a[start : start + 2])
            start += 2
            triples = a[start : start + 3 * m].reshape(m, 3)
            start += 3 * m
            i, j, w = triples.T
            i = i - 1
            j = j - 1
            assert min(i.min(), j.min()) >= 0 and max(i.max(), j.max()) < n
            mask = i != j
            if graph:
                linear = np.bincount(i, w, minlength=n) + np.bincount(j, w, minlength=n)
                if not mask.all():
                    linear -= 2 * np.bincount(i[~mask], w[~mask], minlength=n)
                name = filename
            else:
                linear = np.bincount(i[~mask], w[~mask], minlength=n)
                name = path.stem + "-" + str(idx)
            edges = (
                i[mask].astype(np.int32),
                j[mask].astype(np.int32),
                w[mask].astype(float) * (-2 if graph else 2),
            )

            def check(x, i=i, j=j, w=w, graph=graph):
                assert np.all((x == 0) | (x == 1))
                if graph:
                    return int(w[x[i] != x[j]].sum())
                return int((w * x[i] * x[j] * (1 + (i != j))).sum())

            yield name, linear.astype(float), edges, check, sha
        assert start == len(a), filename


if __name__ == "__main__":
    download()
    print(len(list(instances())))
