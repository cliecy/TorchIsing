"""Equal wall-clock comparisons with restarts.

Every run starts at canonical CPU edge arrays. A method builds its model once,
then restarts with fresh seeds until the last deadline. A candidate counts for
a deadline only if its whole call returned by then. The restart policy never
looks at the deadlines, so one trajectory yields every budget.

Ocean and OpenJij keep their converted model and temperature schedule between
restarts, which returns the same samples as a cold call for the same seed.
TorchIsing has no prepared-model API and pays for validation and CSR
construction on every call.
"""

import argparse, gc, hashlib, json, os, sys, time
from functools import cache
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from .public_data import instances
from .unseen import FAMILIES, NEW_FAMILIES, panel

ROOT = Path("experiments/equal-time")
METHODS = ("hybrid", "ocean", "jij")
DEFAULT = "8x160"
SHARED = [(8, 160), (8, 40), (8, 640), (1, 40), (1, 160), (1, 640), (1, 1000), (1, 2560)]
# The first eight candidates are shared. Four more are specific to each method.
CANDIDATES = {
    m: {f"{r}x{s}": dict(reads=r, sweeps=s) for r, s in SHARED} for m in METHODS
}
CANDIDATES["hybrid"] |= {
    "1x640-single": dict(reads=1, sweeps=640, mode="single"),
    "8x160-single": dict(reads=8, sweeps=160, mode="single"),
    "1x640-pairs": dict(reads=1, sweeps=640, mode="pairs"),
    "1x160-shuffle": dict(reads=1, sweeps=160, mode="shuffle"),
}
CANDIDATES["ocean"] |= {
    "1x640-random": dict(reads=1, sweeps=640, randomize_order=True),
    "1x640-gibbs": dict(reads=1, sweeps=640, proposal_acceptance_criteria="Gibbs"),
    "1x640-linear": dict(reads=1, sweeps=640, beta_schedule_type="linear"),
    "8x160-linear": dict(reads=8, sweeps=160, beta_schedule_type="linear"),
}
CANDIDATES["jij"] |= {
    "1x640-range": dict(reads=1, sweeps=640, use_quantiles=False),
    "8x160-range": dict(reads=8, sweeps=160, use_quantiles=False),
    "1x160-range": dict(reads=1, sweeps=160, use_quantiles=False),
    "8x40-range": dict(reads=8, sweeps=40, use_quantiles=False),
}


def prepare(method, b, edges, config):
    """Return step(seed) -> (score, bits, certified). Building is timed by the caller."""
    i, j, v = edges
    config = dict(config)
    reads, sweeps = config.pop("reads"), config.pop("sweeps")
    if method == "hybrid":
        import torchising as ti

        mode = config.pop("mode", "hybrid")

        def step(seed):
            out = ti.solve_sparse(
                (i, j),
                v,
                linear=b,
                maximize=True,
                num_replicas=reads,
                sweeps=sweeps,
                seed=seed,
                mode=mode,
            )
            return (
                out.best_energy.item(),
                out.best_solution.numpy(),
                out.solver_metadata["parity_certificate"],
            )

        return step

    import dimod

    model = dimod.BinaryQuadraticModel.from_numpy_vectors(
        -b, (i, j, -v), 0.0, dimod.BINARY
    )
    options = dict(num_reads=reads, num_sweeps=sweeps, **config)
    if method == "ocean":
        from dwave.samplers import SimulatedAnnealingSampler

        sampler = SimulatedAnnealingSampler()
    else:
        import openjij
        from openjij.sampler.sa_sampler import geometric_ising_beta_schedule

        sampler = openjij.SASampler()
        model = openjij.model.model.BinaryQuadraticModel(
            dict(model.linear),
            dict(model.quadratic),
            model.offset,
            model.vartype,
            sparse=True,
        )
        options["schedule"], _ = geometric_ising_beta_schedule(
            cxxgraph=model.get_cxxjij_ising_graph()[0],
            num_sweeps=options.pop("num_sweeps"),
            from_qubo=True,
            use_quantiles=options.pop("use_quantiles", True),
        )

    def step(seed):
        result = sampler.sample(model, seed=seed, **options)
        if method == "ocean":
            options.setdefault("beta_range", result.info["beta_range"])
        best = int(result.record.energy.argmin())
        x = result.record.sample[best].copy()
        if result.variables != range(len(b)):
            x = x[np.argsort(np.asarray(result.variables))]
        return -float(result.record.energy[best]), x, False

    return step


def race(build, deadlines, seed, clock=time.perf_counter):
    """Restart until the last deadline (ms). A return exactly on time counts."""
    deadlines = sorted(deadlines)
    out = dict(
        deadlines=deadlines,
        found=[],
        calls=[0] * len(deadlines),
        overtime=[None] * len(deadlines),
        certified_ms=None,
    )
    best = -np.inf
    restart = 0
    start = clock()
    step = build()
    while True:
        score, x, certified = step((seed + 1_000_003 * restart) % 2**31)
        ms = 1000 * (clock() - start)
        restart += 1
        for k, limit in enumerate(deadlines):
            if ms <= limit:
                out["calls"][k] += 1
            elif out["overtime"][k] is None:
                out["overtime"][k] = ms - limit
        if ms <= deadlines[-1]:
            if score > best:
                best = score
                out["found"].append((ms, score, x))
            if certified:
                out["certified_ms"] = ms
        if certified or ms >= deadlines[-1]:
            return out


def trial(method, case, config, deadlines, seed, clock=time.perf_counter):
    """Run, independently rescore every kept candidate, and never raise."""
    name, b, edges, check, sha = case
    row = dict(case=name, n=len(b), edges=len(edges[0]), sha256=sha)
    row |= dict(method=method, seed=seed, deadlines=sorted(deadlines))
    try:
        out = race(lambda: prepare(method, b, edges, config), deadlines, seed, clock)
        kept = []
        for ms, score, x in out["found"]:
            if x.shape != b.shape or not np.isin(x, (0, 1)).all():
                raise ValueError("invalid assignment")
            exact = check(x)
            if abs(exact - score) > 1e-9 * max(1.0, abs(exact)):
                raise ValueError(f"reported {score}, rescored {exact}")
            bits = np.packbits(x.astype(np.uint8)).tobytes().hex()
            kept.append([round(ms, 4), exact, bits])
        row |= out | dict(found=kept)
    except Exception as exc:
        row["error"] = repr(exc)
    return row


def development():
    """Every fifth public case, as in v0.4, plus one new case per generated cell."""
    for k, case in enumerate(instances()):
        if k % 5 == 0:
            yield case
    yield from panel("equal-time-dev", FAMILIES, 1, "dev-")


def frozen(tag):
    yield from panel(tag, FAMILIES + NEW_FAMILIES, 4, "frozen-")


def historical():
    yield from instances()
    yield from panel()


def protocol():
    return json.loads((ROOT / "protocol.json").read_text())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sources():
    """Hash everything that can change a result: solver, harness and generator."""
    files = [p for p in Path("torchising").iterdir() if p.suffix in (".py", ".c", ".h")]
    files += [Path("benchmarks") / f"{f}.py" for f in ("budget", "public_data", "unseen")]
    return {str(p): digest(p.read_bytes()) for p in sorted(files)}


def freeze():
    """Pin sources and package versions. The instances follow from the result."""
    from importlib.metadata import version

    names = ("torch", "numpy", "dimod", "dwave-samplers", "openjij", "jij-cimod")
    settings = protocol() | dict(
        python=sys.version.split()[0],
        packages={n: version(n) for n in names},
        sources=sources(),
    )
    (ROOT / "protocol.json").write_text(json.dumps(settings, indent=2) + "\n")


def frozen_tag():
    """Seed the evaluation panel from the committed protocol itself.

    No instance can be drawn before the protocol is final, and any later edit
    yields a different panel.
    """
    return "frozen-" + digest((ROOT / "protocol.json").read_bytes())


def canonical(case):
    """Hash coefficients in a fixed edge order, independent of file format."""
    _, b, (i, j, v), _, _ = case
    lo, hi = np.minimum(i, j), np.maximum(i, j)
    order = np.lexsort((hi, lo))
    parts = b.astype("<f8"), lo[order].astype("<i4"), hi[order].astype("<i4")
    return digest(b"".join(p.tobytes() for p in (*parts, v[order].astype("<f8"))))


def manifest():
    """Record the frozen panel and prove it shares no instance with older data."""
    seen = {canonical(c): c[0] for c in (*development(), *historical())}
    rows = {}
    for case in frozen(frozen_tag()):
        h = canonical(case)
        assert h not in seen, (case[0], seen[h])
        seen[h] = case[0]
        rows[case[0]] = dict(n=len(case[1]), edges=len(case[2][0]), sha256=h)
    return dict(tag=frozen_tag(), cases=rows)


def size_class(case, settings):
    work = len(case[1]) + len(case[2][0])
    return next(c for c in settings["classes"] if work <= (c["max_work"] or np.inf))


def cases(name, settings):
    if name == "frozen":
        return frozen(frozen_tag())
    return {"dev": development, "historical": historical}[name]()


@cache
def load(name):
    settings = protocol()
    return {c[0]: c for c in cases(name, settings)}, settings


def plan(name, cls, settings, arms):
    """List (arm, method, config, deadlines). Budgets sharing a config share a run."""
    jobs = []
    limits = cls["budgets_ms"]
    for arm in arms:
        for method in METHODS:
            if arm == "tune":
                jobs += [(arm, method, c, limits) for c in CANDIDATES[method]]
            elif arm == "default":
                jobs.append((arm, method, DEFAULT, limits))
            else:
                chosen = settings["tuned"][cls["name"]][method]
                for config in dict.fromkeys(chosen):
                    own = [t for t, c in zip(limits, chosen) if c == config]
                    # Reference runs only need the longest budget.
                    if arm == "reference":
                        if limits[-1] not in own:
                            continue
                        own = limits[-1:]
                    jobs.append((arm, method, config, own))
    return jobs


def pin(cpus):
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {cpus.get()})
    # Load libraries and warm every method before anything is timed.
    import torch

    torch.set_num_threads(1)
    tiny = next(panel("warmup", ("sparse",), 1))
    for method in METHODS:
        trial(method, tiny, CANDIDATES[method][DEFAULT], [50], 0)
    gc.freeze()


def work(task):
    name, case_name, seed, ordinal, arms = task
    known, settings = load(name)
    case = known[case_name]
    cls = size_class(case, settings)
    jobs = plan(name, cls, settings, arms)
    if "tune" not in arms:
        for method in METHODS:
            trial(method, case, CANDIDATES[method][DEFAULT], [0], 0)
    shift = (ordinal + seed) % len(jobs)
    rows = []
    for arm, method, config, limits in jobs[shift:] + jobs[:shift]:
        gc.collect()
        row = trial(method, case, CANDIDATES[method][config], limits, seed)
        rows.append(dict(arm=arm, config=config, size=cls["name"], **row))
    return rows


def key(row):
    return row["arm"], row["method"], row["config"], row["case"], row["seed"]


def run(name, arms, seeds, cpus, path, only=None):
    known, settings = load(name)
    if name == "frozen":
        assert settings["sources"] == sources(), "sources changed after the freeze"
    order = sorted(known.values(), key=lambda c: -len(c[1]) - len(c[2][0]))
    tasks = [
        (name, c[0], seed, k, arms)
        for seed in seeds
        for k, c in enumerate(order)
        if only is None or c[0] in only
    ]
    done = set()
    if path.exists():
        done = {key(json.loads(line)) for line in path.open()}
    todo = []
    for t in tasks:
        jobs = plan(name, size_class(known[t[1]], settings), settings, arms)
        have = [(a, m, c, t[1], t[2]) in done for a, m, c, _ in jobs]
        assert all(have) or not any(have), ("partial task", t)
        if not all(have):
            todo.append(t)
    context = get_context("spawn")
    slots = context.Queue()
    for cpu in cpus:
        slots.put(cpu)
    begin = time.time()
    with context.Pool(len(cpus), pin, (slots,)) as pool, path.open("a") as f:
        for k, rows in enumerate(pool.imap_unordered(work, todo), 1):
            f.write("".join(json.dumps(r) + "\n" for r in rows))
            f.flush()
            if k % 100 == 0 or k == len(todo):
                print(k, len(todo), round(time.time() - begin), "s", flush=True)


def calibrate(cpu):
    """Print cold default call times on the development set, used to set budgets."""
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {cpu})
    for case in development():
        times = {}
        for method in METHODS:
            samples = []
            for seed in range(3):
                start = time.perf_counter()
                prepare(method, *case[1:3], CANDIDATES[method][DEFAULT])(seed)
                samples.append(1000 * (time.perf_counter() - start))
            times[method] = round(sorted(samples)[1], 3)
        size = len(case[1]) + len(case[2][0])
        print(json.dumps(dict(case=case[0], work=size, **times)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=["calibrate", "dev", "historical", "frozen", "freeze", "manifest"])
    p.add_argument("--arms", nargs="+", default=["default", "tuned"])
    p.add_argument("--seeds", type=int, nargs=2, help="first and last, inclusive")
    p.add_argument("--cpus", type=int, nargs="+", default=[1])
    p.add_argument("--only", nargs="+")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.panel == "calibrate":
        calibrate(a.cpus[0])
    elif a.panel == "freeze":
        freeze()
    elif a.panel == "manifest":
        path = ROOT / "frozen-manifest.json"
        path.write_text(json.dumps(manifest(), indent=1) + "\n")
    else:
        run(a.panel, a.arms, range(a.seeds[0], a.seeds[1] + 1), a.cpus, a.out, a.only)
