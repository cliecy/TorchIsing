"""Print descriptive statistics from the v0.2 archive."""

from pathlib import Path
import json
import statistics as st

for path in [
    *sorted(Path("experiments").glob("devices*.jsonl")),
    Path("experiments/ocean.jsonl"),
    Path("experiments/holdout.jsonl"),
]:
    groups = {}
    for row in map(json.loads, path.read_text().splitlines()):
        key = (row.get("case", row.get("n")), row.get("method", row.get("backend")))
        groups.setdefault(key, []).append(row)
    for key, rows in groups.items():
        times = [r["ms"] for r in rows]
        scores = [
            st.mean(r["energy"]) if isinstance(r["energy"], list) else r["energy"]
            for r in rows
        ]
        hits = (
            sum(r["opt"] == e for r, e in zip(rows, scores))
            if rows[0]["opt"] is not None
            else "-"
        )
        print(
            *key,
            len(rows),
            *(
                round(v, 4)
                for v in (
                    st.median(times),
                    st.mean(times),
                    st.stdev(times),
                    st.mean(scores),
                )
            ),
            hits,
        )
