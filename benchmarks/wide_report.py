import json, statistics as st, sys

for file in sys.argv[1:]:
    rows = list(map(json.loads, open(file)))
    for n in sorted({r["n"] for r in rows}):
        group = [r for r in rows if r["n"] == n]
        print(n, len(group))
        for method in ("baseline021", "torchising"):
            t = [r[method]["ms"] for r in group]
            print(
                method,
                *(
                    round(x, 3)
                    for x in (
                        st.median(t),
                        st.mean(t),
                        st.stdev(t),
                        st.median(r[method]["prep_ms"] for r in group),
                        st.median(r[method]["extra_bytes"] for r in group) / 2**20,
                    )
                ),
            )
