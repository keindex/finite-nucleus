#!/usr/bin/env python3
"""Run representative nuclei directly from a source checkout."""
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from finite_nucleus.workflows.batch import main


if __name__ == "__main__":
    raise SystemExit(main(ROOT))
