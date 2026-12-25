"""Print how many tests ran or were skipped for each backend."""

import re
from collections import Counter

ACCELERATORS = {
    "Metal": re.compile(r"mps|test_mac", re.I),
    "CUDA": re.compile(r"cuda|test_gpu|test_wide", re.I),
}


def pytest_terminal_summary(terminalreporter):
    tally = {name: Counter() for name in ("CPU or shared", *ACCELERATORS)}
    for status in ("passed", "failed", "skipped"):
        for report in terminalreporter.stats.get(status, ()):
            owner = next(
                (n for n, p in ACCELERATORS.items() if p.search(report.nodeid)),
                "CPU or shared",
            )
            tally[owner][status] += 1
    terminalreporter.section("backend coverage")
    for name, c in tally.items():
        terminalreporter.line(
            f"{name}: {c['passed'] + c['failed']} executed "
            f"({c['failed']} failed), {c['skipped']} skipped"
        )
