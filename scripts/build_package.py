"""Build a wheel from a fresh source tree without stale local build products."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist")
    parser.add_argument("--no-build-isolation", action="store_true",
                        help="use the current environment's installed build tools")
    args = parser.parse_args(argv)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix="finite-nucleus-build-") as directory:
        source = Path(directory)
        for name in ("pyproject.toml", "README.md"):
            shutil.copy2(ROOT / name, source / name)
        shutil.copytree(
            ROOT / "src" / "finite_nucleus", source / "src" / "finite_nucleus",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
        )
        command = [sys.executable, "-m", "pip", "wheel", str(source),
                   "--no-deps", "--wheel-dir", str(output)]
        if args.no_build_isolation:
            command.append("--no-build-isolation")
        subprocess.run(command, cwd=source, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
