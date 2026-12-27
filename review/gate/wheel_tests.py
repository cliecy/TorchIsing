"""Run the shipped tests against a wheel installed in a fresh virtualenv."""

import os
import shutil
import sys
from importlib.metadata import distribution
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import torchising


def main():
    package = Path(torchising.__file__).resolve()
    dist = distribution("torchising")
    if (not sys.flags.isolated or sys.prefix == sys.base_prefix
            or not package.is_relative_to(Path(sys.prefix).resolve())
            or package != dist.locate_file("torchising/__init__.py").resolve()
            or "torchising/__init__.py" not in {str(p) for p in dist.files or ()}):
        raise SystemExit("Use python -I with a wheel installed in a fresh venv")
    print("Testing", package, flush=True)
    source = Path(__file__).resolve().parents[2]
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        files = list(source.glob("tests/test_*.py"))
        for line in (source / "MANIFEST.in").read_text(encoding="utf-8").splitlines():
            if line.startswith("include "):
                files.extend(source / name for name in line.split()[1:]
                             if name.startswith(("tests/", "examples/", "benchmarks/", "tools/", "experiments/")))
        for path in files:
            dest = root / path.resolve().relative_to(source)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
        # Historical imports use both benchmarks.* and top-level test_devices.
        sys.path[:0] = [str(root), str(root / "tests")]
        previous = Path.cwd()
        try:
            os.chdir(root)
            return pytest.main(["--import-mode=importlib", "-q", "-rs",
                                *(sys.argv[1:] or ["tests"])])
        finally:
            os.chdir(previous)


if __name__ == "__main__":
    sys.exit(main())
