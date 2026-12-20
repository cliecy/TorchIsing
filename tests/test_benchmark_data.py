"""Small independent checks for benchmark sign and factor conventions."""

import numpy as np
import itertools
from benchmarks import public_data
from benchmarks.unseen import panel


def test_file_conventions(tmp_path, monkeypatch):
    monkeypatch.setattr(public_data, "ROOT", tmp_path)
    monkeypatch.setattr(public_data, "files", lambda: [("G1", ""), ("bqp3.txt", "")])
    (tmp_path / "G1").write_text("3 2\n1 2 4\n2 3 -3\n")
    (tmp_path / "bqp3.txt").write_text("1\n3 3\n1 1 5\n1 3 -4\n2 3 7\n")
    for name, b, (i, j, v), check, _ in public_data.instances():
        for bits in itertools.product([0, 1], repeat=3):
            x = np.array(bits)
            a, c, d = bits
            expected = (
                4 * (a != c) - 3 * (c != d)
                if name == "G1"
                else 5 * a - 8 * a * d + 14 * c * d
            )
            assert expected == check(x) == b @ x + v @ (x[i] * x[j])


def test_unseen_objectives():
    g = np.random.default_rng(413)
    cases = set()
    for name, b, (i, j, v), check, _ in panel():
        x = g.integers(0, 2, len(b))
        assert check(x) == b @ x + v @ (x[i] * x[j])
        cases.add(name)
    assert len(cases) == 120
