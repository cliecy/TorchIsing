import json, statistics as st, sys
from pathlib import Path

path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("experiments/v0.1-pilot/runs.jsonl")
data = list(map(json.loads, path.read_text().splitlines()))
print(
    "|N|Batch|Backend|Median ms|Mean ms ± SD|95% t interval ms|Median extra MiB|Mean score|Exact hits|"
)
print("|---|---|---|---|---|---|---|---|---|")
for n in (16, 512, 128):
    for name in ("v0", "torch", "triton"):
        rows = [d for d in data if d["n"] == n and d["backend"] == name]
        assert sorted(d["seed"] for d in rows) == list(range(10))
        times = [d["ms"] for d in rows]
        mean, sd = st.mean(times), st.stdev(times)
        margin = 2.262 * sd / 10**0.5
        mem = st.median(d["extra_bytes"] for d in rows) / 2**20
        score = st.mean(st.mean(d["energy"]) for d in rows)
        hits = sum(d["energy"][0] == d["opt"] for d in rows) if n == 16 else "?"
        print(
            f"|{n}|{rows[0]['b']}|{name}|{st.median(times):.3f}|{mean:.3f} ± {sd:.3f}|{mean - margin:.3f}–{mean + margin:.3f}|{mem:.3f}|{score:.2f}|{hits}|"
        )
